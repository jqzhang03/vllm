# Native KV cache engine for Qwen3-0.6B

This document describes the C++ KV cache management engine built for the
Qwen3-0.6B GQA workload in `Task.md`: where the code lives, what each layer
owns, which invariants the C++ core enforces, how it is configured, and what
has been validated on the development machine.

## Validated target

| Fact | Value |
| --- | --- |
| Model | Qwen3-0.6B (`/home/zjq/huggingface/Qwen3-0.6B`), BF16 |
| GPU | 1 × NVIDIA RTX 5060 Ti 16 GB (SM120), TP=1, WSL2 |
| Attention backend | `FLASH_ATTN` (28 layers) |
| KV cache layout | `LBHNC` as reported by vLLM (same byte size as `LBNHC`) |
| GQA geometry | 16 Q heads, 8 KV heads, head dim 128 (2 Q heads per KV head), 28 layers |
| GPU block size (offload chunk) | 64 tokens (16/32 also supported by the adapter) |
| Bytes per chunk | `28 × 2 × 8 × 128 × 2 B × 64 = 7,340,032` B (7 MiB) |
| GPU KV budget (first round) | 1 GiB → 146 blocks × 64 tokens = 9,344 tokens |
| DRAM budget (first round) | 2 GiB → 292 chunks × 7 MiB = 2,143,289,344 B |
| SSD budget (first round) | 8 GiB → 1,170 slots × 7 MiB |

The Python adapter checks these numbers before C++ sees a pointer. C++ only
receives byte spans, slot descriptors and queue budgets; it has no model
knowledge.

## Where the code lives

```text
TieringOffloadingSpec                                  vllm/v1/kv_offload/tiering/spec.py
  └─ TieringOffloadingManager                          vllm/v1/kv_offload/tiering/manager.py
       ├─ primary tier: CPU / DRAM staging             vllm/v1/kv_offload/cpu/
       │    (optionally native_dram, see below)        vllm/v1/kv_offload/native_dram/
       └─ secondary tier: native_ssd                   vllm/v1/kv_offload/tiering/native_ssd/
            └─ NativeSsdTierManager                    manager.py (adapter, layout validation,
            │   │                                      events, metrics, reload policy)
            │   └─ NativeKVEngine                      vllm.fs_io_C (C++ extension)
            │        csrc/native_kv_cache.{h,cpp}      slot store, LRU, refs, queues, threads
            │        csrc/native_kv_cache_py.cpp       CPython bindings
            └─ CPU primary (GPU↔DRAM stages)           unchanged CUDA copy stream
```

`NativeKVEngine` is compiled into the existing `fs_io_C` CMake extension target
(`CMakeLists.txt`: `csrc/fs_io.cpp`, `csrc/native_kv_cache*.cpp`,
`csrc/native_kv_dram*.cpp`, `csrc/native_kv_copy*.cpp`), so no new build entry
is required. The old `batch_lookup`/`batch_store_block`/`batch_load_block`
helpers stay unchanged.

## C++ engine (`NativeKVEngine`)

The engine owns one preallocated file of `num_slots × slot_stride` bytes,
where `slot_stride = align_up(slot_bytes, 4096)` and `slot_bytes` is the
primary chunk stride. Slot `i` starts at `i × slot_stride` and holds the
chunk's bytes in exactly the order they appear in the DRAM staging row: the
SSD tier reads and writes whole chunks with one `pread`/`pwrite` and never
translates per-layer addresses.

### State and invariants

Each slot has a state (`FREE`, `WRITING`, `READY`), a generation counter, a
reader reference count and a key. The key index maps `OffloadKey` bytes to a
slot. The LRU list contains **only READY, unpinned** slots, ordered oldest to
newest; therefore eviction is an O(1) pop from the front and a pinned slot can
never be selected. All metadata is guarded by one mutex; the worker threads
perform the file I/O outside the lock.

- **Publish only after write**: a store allocates `WRITING` slots and inserts
  the key into the index, but `lookup` reports a hit only once a slot is
  `READY`. A slot becomes `READY` (and joins the LRU tail) only after its full
  `pwrite` loop succeeded. A failed write removes the key from the index and
  returns the slot to the free list. Keys already present (READY or a write in
  flight) are skipped as duplicate writes; they count zero bytes and cause no
  I/O. A store job that needs more slots than free + evictable slots fails
  without evicting unrelated entries. Every submitted key gets a per-key
  outcome (`FinishedJob.store_outcomes`, see "Per-key store outcomes").
- **Refcount protection**: a load pins the longest readable prefix at submit
  time: its slots leave the LRU list and have `refs++`, so they survive
  eviction by concurrent stores. A slot is reused only after its last reference
  is released. A load failure invalidates the corrupt slot (key removed,
  `invalid=true`), unpins the rest of the batch, and frees each invalid slot
  when its last reader lets go — two concurrent readers of one slot keep it
  pinned until both finish.
- **LRU recency**: a lookup never changes recency. A *successful* read
  completion moves the slot to the MRU tail; a failed or aborted read keeps its
  slot cold (or invalidates it). Unread tail keys of a failed batch are put at
  the cold end, not refreshed.
- **Partial loads**: a batch stops at the first unreadable/failed chunk and
  reports the prefix that did load (`FinishedJob.successful_keys`), matching the
  filesystem tier's contract. The scheduler keeps the loaded prefix and
  recomputes only the failed tail.
- **Bounded queues**: `submit_store`/`submit_load` count jobs from submit until
  `poll_finished()` reclaims them; each direction is capped at
  `max_inflight_jobs` (default 64, maximum 64). At the cap `submit_*` returns
  `False` and the Python tier reports a failed `JobResult`; it never blocks the
  scheduler thread. `drain()` waits for queued + executing jobs without waiting
  for polling.
- **Generations**: every allocation bumps a generation. Worker completions
  validate `(slot, generation)` before publishing or unpinning, so a late
  completion can never touch a reused slot.

### File and I/O details

- The parent directory is created; the file is opened `O_RDWR|O_CREAT|O_CLOEXEC`
  and locked exclusively with `flock(LOCK_EX|LOCK_NB)` (a second engine on the
  same file fails fast). Its size is fixed with `ftruncate`; extents are
  reserved with `fallocate` when the filesystem supports it
  (`preallocated=true`), otherwise the file stays sparse (`preallocated=false`).
- `use_o_direct` is `null`/auto, `true` or `false`. Auto probes the target
  directory with an aligned page write. O_DIRECT is enabled only when the chunk
  is page aligned and its length is a multiple of the alignment, and the final
  `open` succeeds. Otherwise the engine records buffered I/O. The actual mode
  is exposed as `io_mode` (`o_direct`/`buffered`), logged, written to
  `native_ssd_config.json` and published as the `native_ssd_io_mode` label.
- With O_DIRECT, an unaligned caller buffer is staged through a per-worker
  aligned scratch buffer; aligned buffers are read/written directly. Buffered
  mode does not stage.
- Short reads (a pread that reaches EOF before `slot_bytes`) classify as
  corrupt: the slot is invalidated and the key is removed so the scheduler
  recomputes it. Short writes (a partial pwrite, or `EFBIG`/`ENOSPC`/`EDQUOT`)
  fail the job and do not publish the key. Other errno values increment
  `io_errors` and leave `last_errno` for diagnostics. All counters are in
  `stats()`.
- `clear_index()` drops keys without truncating the file (requires drained
  I/O); `shutdown()` stops accepting work, lets queued jobs finish, joins the
  workers, closes the file and is idempotent. `set_io_paused(reads, writes)` is
  a diagnostic gate used by deterministic concurrency tests.

### Python bindings

`vllm.fs_io_C.NativeKVEngine(path, num_slots, slot_bytes, region_ptr,
region_chunks, chunk_bytes, read_threads=2, write_threads=2,
max_inflight_jobs=64, use_o_direct=-1, alignment=4096)` exposes `lookup`,
`lookup_many`, `submit_store`, `submit_load`, `poll_finished`, `drain`,
`clear_index`, `set_io_paused`, `shutdown`, `stats`, plus `io_mode`, `path`,
`closed`. `poll_finished()` returns dicts with `job_id`, `is_load`, `success`,
`successful_keys`, `store_outcomes`, `evicted_keys`, `transfer_bytes`,
`transfer_time`, `queue_time`, `wait_time` and a `time.monotonic()`-compatible
`finished_at`. The bindings are stable-ABI (`Py_LIMITED_API=0x030b0000`) and
release the GIL in `drain`/`shutdown`/construction.

Optional `read_parallel_min_chunks`, `read_sub_batch_chunks`,
`read_max_parallel_batches`, `read_max_inflight_chunks` and
`read_max_inflight_bytes` constructor keyword arguments enable bounded
intra-job parallel reads (see "Bounded intra-job parallel SSD reads").
`cancel_load(job_id)` cancels an unfinished load job and
`set_read_batch_delay(job_id, batch_index, seconds)` is a one-shot diagnostic
hook for deterministic out-of-order tests; `stats()` adds the parallel-read
snapshot and counters described below.

### Per-key store outcomes

`FinishedJob.store_outcomes` has one `StoreOutcome` per submitted key, in
submission order; the binding exposes it as a list of strings in
`poll_finished()` dicts (empty for load jobs):

- `published` — this job allocated a `WRITING` slot and made it `READY`;
- `replica` — a READY copy of the key already existed at submit (no I/O);
- `inflight_duplicate` — the key was `WRITING` at submit and the write it
  followed published it;
- `failed` — short write, invalid chunk, insufficient capacity, an entry not
  reached after an earlier failure, or a duplicate whose original write
  failed.

`success` is true iff no key is `failed`; `successful_keys` lists the
non-`failed` keys in submission order and `transfer_bytes` counts only
`published` slots (`published × slot_bytes`). An in-flight duplicate does no
I/O and reports no result until the `WRITING` slot it follows settles: the
original job publishes the slot or frees it. It then resolves to
`inflight_duplicate` (the key is readable) or `failed`. A job may mix its own
writes and duplicates, including repeated keys within one job (a later
occurrence follows the earlier write); all entries are resolved before its
single `FinishedJob` is reported. Waiting jobs remain in the write budget and
keep `drain()` blocked until reported.

### Completion timings and partial-success accounting

`FinishedJob` scalar fields are default-initialised to zero, so every path that
completes without a worker — empty batches, invalid chunks, insufficient
capacity, a load miss and an all-READY replica — reports `transfer_time`,
`queue_time` and `wait_time` as `0.0`. Real jobs define:

- `queue_time`: submit → worker start.
- `transfer_time`: actual I/O time of this job's own worker (start → last
  written/read item); excludes queueing and dependency waits.
- `wait_time`: time a store job waited for another job's in-flight publish
  (`inflight_duplicate` followers): from its own writes ending (or submit for a
  job with no writes) until all followed keys settle. Zero for loads and for
  stores without followed deps.
- `transfer_bytes`: actual I/O bytes (all read chunks, including ones read past
  a failed gap; newly published bytes for a store). Deduplicated stores
  report 0.

Tiering aggregates keep three quantities apart: `READ_BYTES`/`WRITE_BYTES` are
actual I/O bytes; `READ_REUSABLE_BYTES` is the contiguous reloadable prefix
(`successful_keys × chunk`) and may be smaller than `READ_BYTES` after a
partial read; `WRITE_WAIT_TIME` is the dedupe wait and is separate from
`WRITE_TIME`. Partial successes are counted, not skipped: a short write still
adds its published bytes/time, and a short read uses the tier-reported
`transfer_bytes` instead of estimating from the prefix. Failure counters
(`PROMOTION_JOB_FAILURES`, `CASCADE_JOB_FAILURES`) are unchanged.

## Python adapter (`native_ssd`)

`NativeSsdTierManager` (`type: "native_ssd"`, registered in
`tiering/factory.py`) implements the normal `SecondaryTierManager` contract:

- **Layout validation**: checks `blocks_per_chunk == 1`, `world_size == 1`,
  direct (non-canonical) layout, and for Qwen3-0.6B BF16: 28 layers in one KV
  group, `LBNHC`/`LBHNC`, and `bytes_per_chunk == 28 × 2 × 8 × 128 × 2 ×
  tokens_per_block`. Other models pass structural checks with a warning.
  Startup records model, dtype, layout, tokens per block, layer page bytes,
  chunk bytes, slot count/stride, size, I/O mode, thread counts and reload
  policy to the log and `<root_dir>/native_ssd_config.json`.
- **Mapping**: one `TransferJob` becomes one C++ job; keys and primary chunk ids
  are passed through unchanged. `lookup` is a synchronous in-memory index probe
  (`HIT`/`MISS`, never `RETRY`). No async lookup manager or Python I/O thread
  pool is needed; the C++ workers are the only I/O threads.
- **Loads**: `submit_load` runs on the scheduler thread under the manager lock
  (as the base contract allows), materializes the primary destination slots
  synchronously, and hands the job to C++. A failed materialization reports a
  successful no-op job, which the tiering manager treats as a failed promotion.
  If the read queue is full, a failed `JobResult` makes the scheduler recompute.
  Reads are sequential unless `read_parallel_min_chunks` opts into bounded
  sub-batch reads; both paths keep one `job_id` and one final `JobResult`.
- **Store outcomes / partial loads**: a store `JobResult` carries
  `store_outcomes` (the engine's per-key codes) aligned with the job's keys;
  a rejected store reports every key as `failed`. Loads map directly to
  `JobResult`, including `successful_keys` for a partially loaded batch. Failed
  load keys are already removed from the SSD index, so the same request's next
  lookup misses and recomputes instead of livelocking.
- **Events**: with `enable_kv_events` and global KV events enabled, a store
  emits one stored event for the keys it newly published (`published` only —
  a partially published prefix announces that prefix; replicas, in-flight
  duplicates and failed keys announce nothing) and each evicted slot emits a
  removed event.
- **Metrics**: `vllm:kv_offload_native_ssd_*` counters/gauges (see
  `docs/features/kv_offloading_usage.md`). Tiering read/write bytes for
  `tier="1:native_ssd"` come from `JobResult.transfer_bytes` as with any tier.
- **Reload policy**: `min_reload_tokens`/`min_reload_chunks` and
  `max_reload_inflight_jobs` implement the Task.md "SSD 回载策略" experiment.
  When the scheduler's prefix walk reaches the first key missing from
  GPU/DRAM, the tier inspects the request's ordered keys
  (`ReqContext.get_prefix_keys`) and measures the contiguous run present in
  SSD. A run below the threshold — or a congested read queue — is reported as
  `MISS` for the whole request, so the scheduler recomputes instead of
  promoting. GPU and DRAM hits before that point are untouched. The decision is
  made once per request before any promotion is initiated and is recorded in
  `_reload_decisions`, counters and debug logs. The default threshold for a
  validated Qwen3-0.6B config is 5120 tokens — the measured crossover on the
  development machine with sequential SSD reads (4K reload was no faster than
  recompute; 5K reload was ~15% faster at both 1 and 4 req/s; 6K–8K benefited
  more). Other layouts default to 0 (always reload); `min_reload_tokens=0`
  restores that measurement mode for Qwen3.

## Bounded intra-job parallel SSD reads

`native_ssd` opts into bounded intra-job parallel reads with these tier config
keys. All default to the legacy sequential path; invalid values are rejected
at construction. The same names are `NativeKVEngine` keyword arguments, and
the resolved values appear in `layout_info` / `native_ssd_config.json`, the
startup log line and `config_info` (`native_ssd_read_*` labels).

| key | default | meaning |
| --- | --- | --- |
| `read_parallel_min_chunks` | `0` | a load job whose readable prefix has at least this many chunks uses sub-batches; `0` disables it (opt in with e.g. `64`) |
| `read_sub_batch_chunks` | `32` | chunks per sub-batch |
| `read_max_parallel_batches` | `2` | max active (queued or running) sub-batches of one job |
| `read_max_inflight_chunks` | `0` | global cap on dispatched sub-batch chunks; `0` = unlimited, otherwise `>= read_sub_batch_chunks` |
| `read_max_inflight_bytes` | `0` | global cap on dispatched sub-batch bytes; `0` = unlimited, otherwise `>= read_sub_batch_chunks * slot_bytes` |
| `read_congestion_min_jobs` | `0` | with at least this many readable load jobs outstanding, a parallel job keeps one active sub-batch (fairness for short/on-demand loads); `0` = off |

Jobs with fewer readable items than the threshold keep the legacy `read_q_` /
`execute_load` sequential path. A parallel job pins its readable prefix
exactly as before and splits it into `read_sub_batch_chunks` sub-batches
(the last one may be shorter). A dispatcher keeps at most
`read_max_parallel_batches` sub-batches of a job active, checks both global
in-flight budgets and rotates jobs: the next sub-batch goes to the job that
has waited longest (round-robin across jobs). Read worker threads pop queued
sub-batches and read each sub-batch sequentially with the worker's scratch
buffer. One job keeps one `job_id` and emits one `FinishedJob`; `drain()`
waits for every queued or running sub-batch and `clear_index()` requires
drained state.

Completion order is irrelevant: every item records `ok` / `failed`, and at
finalization the job reports the longest contiguous `ok` prefix as
`successful_keys` (`success` requires no failure, no cancel, no missing tail
and the whole readable prefix read). `transfer_bytes` counts every
successfully read chunk, including a completed sub-batch beyond a failed gap;
unread items transfer nothing. A short read invalidates its slot as in the
sequential path; that sub-batch stops and the job stops dispatching further
sub-batches, while already-running sub-batches finish. Unread and unstarted
items keep their source pins until the job finalizes, then are released to the
cold end of the LRU (or freed when invalidated). Destination chunks of unread
items are never written; the tier releases a promotion's destination
allocation only after the single result.

`read_congestion_min_jobs` (default `0` = off) caps a parallel job to **one
active sub-batch** whenever at least that many readable load jobs are
outstanding (`pending_read_`, i.e. parallel and queued sequential loads). This
keeps one read worker free for short/on-demand loads instead of letting a long
job hold both threads for its next sub-batch; a lone long job is unaffected and
still uses `read_max_parallel_batches`. It is an opt-in fairness knob.

`NativeKVEngine.cancel_load(job_id)` cancels an unfinished load job: queued
(not started) sub-batches are dropped and undispatched sub-batches never
start; running sub-batches finish; the single result is `success=false` with
the contiguous prefix read so far. It returns `False` for unknown, finished
(late) or repeated cancels. Cancelling a queued or running sequential load
behaves the same way (a running sequential load stops between items).

Engine `stats()` exposes parallel-read telemetry: `parallel_read_jobs`,
`queued_read_tasks`, `running_read_tasks`, `inflight_read_chunks`,
`inflight_read_bytes`, `peak_inflight_read_chunks`,
`peak_inflight_read_bytes`, `read_batches_dispatched`,
`read_batches_completed`, `read_batches_cancelled` (queued sub-batches
dropped) and `cancelled_read_jobs`. `set_read_batch_delay(job_id,
batch_index, seconds)` is a one-shot diagnostic hook for deterministic
out-of-order tests.

## Phase status relative to `Task.md`

| Phase | Item | Status |
| --- | --- | --- |
| A | Qwen3-0.6B smoke test; GPU / GPU+DRAM / GPU+DRAM+fs baselines | Measured on WSL2; results retained in `TASK_REPORT.md` |
| B | `native_ssd` tier, fixed-capacity slot file, quota/LRU/refcounts, bounded queues, completion polling, O_DIRECT fallback, CPU + GPU validation | Implemented; 43 tier/engine tests + real Qwen3-0.6B GPU hit/byte validation |
| C | Reload policy (threshold/congestion) | Implemented in `native_ssd`, configurable; 9 policy tests + real threshold run (tier E) |
| C | Cross-layer GQA copy descriptors | Implemented as opt-in `native_copy_plan`; 36 tests; see "Cross-layer copy plan" |
| C | GPU block granularity 16/32/64 ablation | Implemented and measured for 16/32/64-token blocks; 64-token block recommended (`TASK_REPORT.md` §9.1) |
| C | DRAM slots/index/refs/LRU in C++ | Implemented as opt-in `primary_backend: native`; 17 tests incl. parity; GPU-validated (`TASK_REPORT.md` §9.2) |
| D | C++ GPU logical block pool | Not implemented; existing `BlockPool` remains the only backend |
| D | DRAM pressure-triggered SSD demotion (`ssd_write_policy`) | Implemented for native DRAM + one `native_ssd` tier (`eager` default unchanged); unit and lifecycle tests; see "DRAM pressure-triggered SSD demotion" |
| P1 | Bounded intra-job parallel SSD read (`read_parallel_*`) | Implemented opt-in with sub-batch/cancel/budget tests. Measured: single 8K reload p50 271→210 ms / p95 330→273 ms and SSD read p50 220→147 ms (in the 120–160 ms target), but 4×4K/8×2K wall time regressed ~10% (and mixed-read p95 +15%) vs sequential at the initial 64/32/2 settings, so parallel stays **off** by default (`TASK_REPORT.md` §11.6). |
| P1 | Reload threshold default | Lowered from 8192 to 5120 tokens after the 4096/5120/8192 calibration: 4K reload ≈ recompute, 5K reload ~15% faster at 1 and 4 req/s (`TASK_REPORT.md` §11.6). |
| P0 (2026-12-18 22:00 plan) | Immediate completion timings; dedupe wait vs I/O time | `FinishedJob` defaults are zero and all seven no-I/O paths report 0 for `transfer_time`/`queue_time`/`wait_time`; dedupe followers report `wait_time` only. Probe + tests in `TASK_REPORT.md` §12 |
| P0 (2026-12-18 22:00 plan) | Partial-success byte/time accounting | Tiering aggregates use actual `transfer_bytes` for partial reads/writes; adds `READ_REUSABLE_BYTES` and `WRITE_WAIT_TIME`; partial stores no longer skipped; native/tiering/demotion reconciliation tests in `TASK_REPORT.md` §12 |
| P1 (2026-12-18 22:00 plan) | Bounded queued-request SSD→DRAM prefetch; cancel/shared lifecycle | Implemented opt-in (`prefetch_*` budgets, free-slot-only allocation, dedicated counters, timeout/native `cancel_load`, shared-job retention, reset cleanup); tests in `tests/v1/kv_offload/tiering/test_native_prefetch.py`; experiment in `TASK_REPORT.md` §13 |
| P1 (2026-12-18 22:00 plan) | Read fairness / 128-chunk split threshold / prefetch comparison | Prefetch + `read_parallel_min_chunks=128` comparison measured in `TASK_REPORT.md` §13; further sub-batch fairness tuning is future work |

## Build and test

```bash
# From WSL2, repo root: rebuild with the repository's normal editable build;
# set VLLM_CMAKE_BUILD_DIR to reuse an existing CMake build directory.
uv pip install -e . --no-build-isolation
.venv/bin/python -m pytest tests/v1/kv_offload/tiering/test_native_ssd_tier.py -q
```

`fs_io_C` (which contains `csrc/native_kv_*.cpp`) is pure C++20 and only needs
the configured compiler.

## Cross-layer copy plan

`NativeCopyPlan` (`csrc/native_kv_copy.{h,cpp}` + `native_kv_copy_py.cpp`, a
symbol on `vllm.fs_io_C`) is built once from the actual page mapping (CPU row
descriptors + per-ref `tensor_idx`/`page_size_bytes`, mirroring `CopyPlanner`)
and caches each layer's relative offset and size. Given a batch of transfers
(flat `DevicePointers`-ordered GPU pointers + CPU chunk ids) it emits
`(src, dst, size)` descriptors in one call: `build_store`/`build_load` return
the three arrays, `fill` writes them into preallocated numpy arrays. Descriptor
generation is block-major (block → layers), so adjacent layers merge **only**
when `prev.src + size == src` and `prev.dst + size == dst`; otherwise they stay
separate. Multi-block batches keep every chunk independently addressed.

`kv_connector_extra_config["native_copy_plan"] = true` threads the flag through
`CPUOffloadingSpec`/`TieringOffloadingSpec.create_worker` → `CPUOffloadingWorker`
→ `SingleDirectionOffloadingHandler` → `CopyPlanner._fill_ops`. Unsupported
layouts (`blocks_per_chunk != 1`, canonical layout, or a missing symbol) log and
fall back to the Python planner; the default is off and byte-identical.

Measured on a synthetic validated Qwen3 layout (9-trial medians, machine also
serving benchmark traffic): descriptor construction drops from ~52 µs to
0.3–17 µs per transfer for 1–292 blocks (up to 208×; 3.7× at 292 blocks), and
descriptor bytes are identical to the Python planner for both directions. On
the real LBHNC layer-major layout, a block's 28 layer pages are
`num_gpu_blocks × page_size` apart, so cross-layer coalescing does **not**
reduce the 28 descriptors per block there: the win is CPU descriptor-build
time, not fewer copy ops. A block-outer/packed layout would coalesce 28 → 1.
Details and the microbenchmark are recorded in `TASK_REPORT.md`.
On the real Qwen3-0.6B server with `native_copy_plan: true`, the log shows
`native_copy_plan active: 28 KV tensors, 1 groups, 28 layer refs` for all three
handlers and no fallback warning; greedy tokens match the non-plan run.

## Native DRAM primary tier

`primary_backend: "native"` in `TieringOffloadingSpec` replaces the Python
DRAM pool (`CPUOffloadingManager` + `LRUCachePolicy`) with the C++ slot pool
`NativeDramPool` (`csrc/native_kv_dram.{h,cpp}` + `_py.cpp`) while keeping the
existing `SharedOffloadRegion` and GPU↔DRAM CUDA copy stream. The C++ pool owns
slot allocation/free, the key index, reference counts, write-pending state and
the request-rank LRU order (insert rank `(request_rank, -position)`, raised by
request access, recency committed on request finish in tail→head order).
`NativeDramPrimaryTierManager` (`vllm/v1/kv_offload/native_dram/manager.py`)
keeps the admission/retry/event/stats orchestration and mirrors
`CPUPrimaryTierOffloadingManager`'s chunk-id allocation order and
prepare/complete/store/load contract.

Parity and lifecycle tests (`tests/v1/kv_offload/native_dram/test_native_dram.py`):
same-operation-sequence comparison against the Python LRU primary manager
(evicted keys, retried keys, chunk ids, lookups), partial promotion failure,
two pins on one slot, last-reference-release reuse, deferred write release, and
a `TieringOffloadingManager` end-to-end cascade → eviction → promotion through
the native primary and `native_ssd`. Supported configuration is deliberately
narrow: `eviction_policy == "lru"`, no custom policy, `store_threshold < 2`;
`cpu.retain`/`cpu.release` and request-scoped invalidation hints are not
implemented in native mode (the rest of the LRU path is unchanged).

## DRAM pressure-triggered SSD demotion (`ssd_write_policy`)

`TieringOffloadingSpec` accepts `ssd_write_policy: "eager" | "on_eviction"`
(default `"eager"`). `eager` keeps the original path: `complete_store`
publishes the DRAM chunk and immediately cascades it to every eligible
secondary tier. `on_eviction` supports only `primary_backend: "native"` with
exactly one `native_ssd` secondary tier; other combinations are rejected at
spec construction. With `on_eviction`, `complete_store` only publishes the
DRAM copy — an SSD write with free DRAM slots costs zero SSD writes.

### C++ pool reservations

`NativeDramPool` adds an eviction-reservation state (`kReserved`) to its slot
pool:

- `reserve_evictions(max_count, protected_keys)` atomically walks the existing
  LRU evictable set, removes up to `max_count` unprotected victims from the
  key index and the evictable set, and retains their slots. A reserved slot is
  neither free nor evictable nor readable, so a concurrent pin, promotion or
  store can never take it before the demotion reads it. The call is the only
  place an `on_eviction` victim leaves the DRAM cache; `evictions` still counts
  it.
- `commit_evictions(chunk_ids)` releases reserved slots whose SSD copy is
  available; `drop_evictions(chunk_ids)` releases them after a failed,
  not-accepted, or skipped demotion. Both return the slots to the LIFO free
  list. Slot identity is the chunk id, never the key, so a key re-stored while
  its old demotion is in flight is a separate slot.
- `num_reserved_evictions()`, `stats()["reserved_eviction_chunks"]`,
  `eviction_commits` and `eviction_drops` expose admission accounting.
  `get_num_available_chunks()` and `num_evictable()` automatically exclude
  reserved slots, so promotion admission budgets see the reduced capacity and
  use the existing failed-allocation / recompute path.
- `prepare_store(..., allow_eviction=False)` allocates from free slots only and
  returns `None` when the offer does not fit, instead of evicting inline. The
  eager path keeps `allow_eviction=True` by default and is unchanged.
- `reset()` refuses while reserved evictions are outstanding, just as it
  refuses deferred write releases.

### Tiering orchestration

`TieringOffloadingManager` owns the policy (`ssd_write_policy`). With
`on_eviction`, `prepare_store` calls `prepare_store_deferred()`: only free
slots are allocated, and the part that does not fit is returned as
`keys_to_retry` (the connector re-offers it next step, without logging an
allocation failure). The result also reports the capacity shortfall. When the
shortfall exceeds the slots already reserved, the manager calls
`reserve_evictions()` for at most `min(shortfall - reserved, cap - reserved)`
victims, where `cap = num_chunks // 2` (at least one for a non-empty pool).

Each victim is checked against the SSD index's **published** readable copy
(`NativeSsdTierManager.probe_published()`, which uses `NativeKVEngine.probe_many`
without reload-policy side effects or lookup counters):

- published: the DRAM slot is committed (`commit_evictions`) directly, with no
  SSD write (`demotion_reclaimed`);
- not published and the tier can accept a write: all such victims of one
  offer become one asynchronous demotion job (`TieringTransferJob` with
  `is_demotion=True`); the job's chunk ids are the reserved slots, and
  completion partitions the job's per-key `store_outcomes`: `published` slots
  commit and count in `demotion_completed` / `demotion_write_bytes`, `replica`
  and `inflight_duplicate` slots commit as `demotion_reclaimed` (zero new
  bytes), and `failed` slots drop and count in `demotion_failed`. A result
  whose `transfer_bytes` differs from `published × slot_bytes`, or whose
  `success` disagrees with its failed keys, is rejected before any reservation
  is released. Tiers that report no per-key outcomes keep the whole-job
  success rule;
- tier cannot accept a write (read-only or back-pressure): the victim is
  dropped (`drop_evictions`, `demotion_dropped`); a cold copy may be lost.

In-flight demotions are tracked in the normal `_jobs` table, so
`on_schedule_end`, `has_pending_work`, metrics and `reset_cache` handle them
like other primary→secondary jobs. `reset_cache` drains the tier, consumes
every completion and releases all reservations before the primary reset
(asserted). `TieringTransferJob` gains `is_demotion`; `_process_finished_jobs`
dispatches it to `_complete_demotion` instead of the cascade `complete_read`.
`complete_store` skips the eager cascade when the policy is `on_eviction`.
Hand-off stores (`StoreTrigger.ON_HANDOFF`) are not re-offered, so they still
store when free slots exist but never start a demotion for the part that does
not fit.

Duplicate in-flight demotion writes rely on the SSD index: a second demotion
of a key whose SSD write is still in flight submits another store job, which
`NativeKVEngine.submit_store` deduplicates against the `WRITING` entry
(`duplicate_writes`, zero bytes). Its single result waits for the original
write and resolves to `inflight_duplicate` (commit the second DRAM reservation
+ reclaimed) when the original publishes, or `failed` (drop) when the original
fails. Direct reclaim is only allowed for a published readable copy, never for
an in-flight write.

Promotion allocations keep eager eviction: reloads have priority and may evict
non-reserved cold DRAM chunks (reserved demotion slots are protected). If a
promotion cannot allocate, the existing `prepare_write` failure handling marks
the request failed and it recomputes.

Metrics: `on_eviction` adds `vllm:kv_offload_tiering_demotion_{submitted,
completed,failed,dropped,reclaimed,write_bytes}` counters and the
`..._demotion_reserved_slots` gauge (labeled by tier). They are counted per
key: `completed` counts `published` keys, `reclaimed` counts
`replica`/`inflight_duplicate` keys (plus probe-reclaimed victims), `failed`
counts `failed` keys and `write_bytes` sums `published × slot_bytes`. Demotion
jobs are also ordinary primary→secondary transfers, so they count in
`vllm:kv_offload_tiering_write_bytes`/`_write_time`, `cascade_job_failures`
and the tier's `native_ssd_write_bytes`, which is what makes SSD write volume
comparable with `eager`. A partially-published demotion job contributes its
published bytes and actual write time to these counters (it is no longer
dropped from them on failure), while `demotion_write_bytes` /
`demotion_completed` count only the `published` keys. `config_info` adds
`ssd_write_policy` and `ssd_demotion_slot_cap` to the primary series when
`on_eviction` is active.

## Bounded queued-request prefetch (first version)

Tiering supports an opt-in, bounded SSD→DRAM prefetch for requests that are
queued in the scheduler but not scheduled in the current step. The connector's
`_maybe_start_prefetch()` iterates `_req_status` in arrival order for
`WAITING` requests (single full-attention group only), takes each request's
ordered prefix keys from the first chunk beyond locally computed tokens, and
calls `TieringOffloadingManager.prefetch_request()`. The manager:

- skips existing primary hits, then probes the contiguous READY SSD prefix with
  `NativeSsdTierManager.probe_prefetch_run()` (`probe_many`, so engine lookup
  counters and `on_lookup` metrics are not touched) and applies the tier's reload
  admission (threshold / congestion);
- splits the contiguous prefix into **shared in-flight progress** (chunks
  already staged or promoted by another admission/on-demand request) and
  **unique new chunks**. Only the new chunks are budgeted, counted and queued in
  the new promotion job; shared keys are tracked as `_prefetch_consumers` claims
  so an owner finishing early keeps the shared job alive, and a consumer
  cancelling or shortening its prefix releases its claims (orphan shared keys
  count as unused);
- admits the whole run only when `prefetch_max_requests`,
  `prefetch_max_chunks`, `prefetch_max_bytes`, `prefetch_max_inflight_jobs`
  and the free-slot reserve fit. Pending promotions staged in the same step are
  already committed budget: the job budget includes staged prefetch entries and
  the free-slot check subtracts every staged pending load's keys. With
  `max_reload_inflight_jobs > 0`, prefetch also leaves at least one read-queue
  slot free for on-demand reloads. Otherwise the probe is deferred and retried;
- reuses `_initiate_promotion()` bookkeeping (`_inflight_promotion_keys`,
  per-request provenance, pending submission coalescing) so a scheduled request
  shares the in-flight promotion, sees `HIT_PENDING` then `HIT`, and adopts the
  tier's provenance in `commit_hits()`; a completed prefetched key still in
  `_prefetch_keys` is attributed its tier source (disk);
- allocates promotion slots from **free DRAM slots only**
  (`NativeDramPrimaryTierManager.prepare_write_free()`), never evicting resident
  data, and leaves `prefetch_reserve_free_chunks` for on-demand promotions.
  Because prefetch never evicts, the same path is enabled together with
  `ssd_write_policy=on_eviction`: prefetch does not trigger demotion itself,
  cold resident blocks still demote under store pressure, and an on-demand
  reload may evict a prefetched-ready chunk (counted as `evicted_chunks`).

Dedicated counters: `vllm:kv_offload_tiering_prefetch_{probes,requests,chunks,bytes,deferred,consumed_chunks,unused_chunks,cancelled_chunks,evicted_chunks}`.
Chunks are owned by prefetch until consumed by a committed plan, counted unused
when the owner finishes or commits a shorter prefix, evicted before use, or
cancelled. On owner finish or `prefetch_timeout_s`, in-flight prefetch jobs are
cancelled through the native `cancel_load` (native_ssd exposes it) unless
another request's committed plan or shared claim consumes their keys; the
cancelled load still reports its readable prefix as a partial result and the
ordinary completion path releases the unread slots exactly once. Budgets are
released once on rejection, rollback, completion, cancellation and reset;
`reset_cache()` clears prefetch bookkeeping.

## Limitations

- `native_ssd` v1 targets the validated Qwen3-0.6B, single-worker, direct
  layout configuration. TP/PP > 1, canonical layout, multi-group chunks and
  `blocks_per_chunk > 1` are rejected at construction.
- The SSD key index is in memory. Reopening the same slot file after a restart
  starts empty (stale bytes are never exposed as hits); there is no on-disk
  index or cross-process sharing yet. The file is exclusively locked.
- The reload threshold measures the contiguous SSD run from the request's
  ordered key list; it is intentionally conservative (it can only under-count
  when the scheduler's current load window is narrower than the full prefix).
- The C++ GPU logical block pool is not implemented, so `on_eviction` at the
  GPU block layer and GPU block ownership remain with the Python `BlockPool`.
- `ssd_write_policy="on_eviction"` is implemented only for the native DRAM
  primary tier with one `native_ssd` secondary tier. Promotion allocations keep
  eager eviction (reload priority), a hand-off store that does not fit in free
  slots is dropped rather than retried, and the demotion slot cap is fixed at
  half the DRAM slots (no dedicated config key yet). A demotion write that
  fails or is dropped loses the cold SSD copy; the next lookup misses and
  recomputes.
- The native DRAM primary tier is LRU-only and ignores `cpu.retain`/`cpu.release`
  and request-scoped invalidation hints; only `TieringOffloadingSpec` can select
  it (plain `CPUOffloadingSpec` keeps the Python primary tier).
- `native_copy_plan` is opt-in and does not reduce descriptor count on the
  measured LBHNC layer-major layout (it saves descriptor-build CPU time there).
- Weight updates invalidate the native_ssd persistent index after draining and
  consuming in-flight jobs (`invalidate_persistent_cache()`, wired through
  `EngineCore.finish_weight_update`); same-weight `reset_cache()` still keeps
  the SSD index. FS and other persistent tiers opt out (default no-op).
- Round-4 explicit boundaries (2026-12-18): the C++ GPU logical block pool is
  **not** implemented (the P2-1 Python `BlockPool` trace baseline and the
  round-3 migration inventory in `TASK_REPORT.md` §10.6 are the starting
  point), nor are queued-request prefetch, SSD-read/H2D overlap, slot
  generations for GPU blocks, the three-layer placement acceptance or the
  backend comparison; P3 (wider configurations, cross-restart hot reuse /
  multi-instance SSD, weight prefetch) is out of scope.
- Bounded intra-job parallel reads stay opt-in: at the first-round settings
  (`read_parallel_min_chunks=64`, `read_sub_batch_chunks=32`,
  `read_max_parallel_batches=2`, 2 read threads) the single-8K tail improved
  and the SSD read p50 met the 120–160 ms target, but the 4×4K / 8×2K
  concurrent control and the mixed read/write p95 regressed. `min_reload_tokens`
  was lowered to 5120 based on the calibrated crossover (`TASK_REPORT.md`
  §11.5–§11.6).
- Read-thread scaling on the validated 1 GiB GPU-KV / 2 GiB DRAM config:
  4 sequential read threads made single 8K slightly slower (294 vs 271 ms p50)
  and 4×4K / 8×2K much slower (read time ~3×) than 2 threads; the earlier
  round (2 GiB GPU KV) had found 8 threads helped 8×2K. The mainline stays at
  the default `n_read_threads=2`; no claim is made that more threads help the
  validated config.

### Profiling timeline markers (NVTX)

`VLLM_KV_OFFLOAD_NVTX=1` enables optional NVTX instant markers on the
offload path (`vllm/v1/kv_offload/nvtx_trace.py`); the default is a no-op with
no torch import. Markers carry the request id: `kv:lookup_start`,
`kv:lookup_ret` / `kv:lookup_wait`, `kv:promotion_initiate`,
`kv:promotion_submit`, `kv:ssd_load_submit`, `kv:ssd_load_done`,
`kv:dram_ready`, `kv:h2d_submit` and `kv:h2d_done`. Combined with
`VLLM_NVTX_SCOPES_FOR_PROFILING=1` and `nsys profile --trace=cuda,nvtx,osrt`,
they delineate the SSD read, DRAM-ready, H2D and first-model-step phases of a
real SSD-hit request (`TASK_REPORT.md` §11.5).
